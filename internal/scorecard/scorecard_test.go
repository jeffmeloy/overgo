package scorecard

import (
	"cmp"
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
	"time"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/media"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/scorecard/metric"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestServingCountsWhatUsersHit holds the serving summary to the attempts
// users made: a failed attempt counts against its recipe until a later one
// succeeds, and one a gate result depends on -- a validation run's
// deliberate interrupt -- never does. The cells read the summary as a user
// meets the recipe now: the failure since its newest success in the two
// attempts back to it, the failure that success followed counted no longer,
// a whole-output capability's time to its output, and the device memory
// the success peaked at. Each keeps its origin and scope, the serving
// attempts of its recipe, so it compares only with the same population. A
// recipe that has only failed reads its failure cell under the environment
// its attempts ran in, so its first success holds against that cell, and its
// timing cells are gaps: no attempt took a timing. A success that names an
// attempt before it whose record was lost (SQA-820) leaves the share it
// counts unknown, never fewer failures than happened, and reads no time.
func TestServingCountsWhatUsersHit(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "served-model")
	recipeID := testutil.ArtifactID(t, artifact.KindRecipe, "served-recipe")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "served-environment")
	never := testutil.ArtifactID(t, artifact.KindRecipe, "never-succeeded-recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "serving/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: recipeID}, {ID: environment}, {ID: never}}}); err != nil {
		t.Fatal(err)
	}
	observe := func(label string, attempt runrecord.ServingObservation) runrecord.ServingObservation {
		t.Helper()
		attempt.Model, attempt.Recipe, attempt.Environment, attempt.Task = model, cmp.Or(attempt.Recipe, recipeID), environment, recipe.TaskImageGen
		observation := testcheck.Must(runrecord.NewServingObservation(attempt))(t)
		batch := testcheck.Must(observation.Batch("serving/" + label))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return observation
	}
	const peak, wholeOutputNS = 3 << 20, 2_000_000
	observe("fixed", runrecord.ServingObservation{Outcome: runrecord.OutcomeFailed, Failure: "execution_failed", StartedUnixNS: 1, MeasuredNS: 1})
	observe("success", runrecord.ServingObservation{Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: 2, MeasuredNS: wholeOutputNS,
		Resources: runrecord.ServingResources{PeakDeviceBytes: peak}, Preset: media.Preset{Width: 64, Height: 64, Steps: 2, Sampler: "flow Euler"}})
	interrupt := observe("interrupt", runrecord.ServingObservation{Outcome: runrecord.OutcomeFailed, Failure: "execution_failed", StartedUnixNS: 3, MeasuredNS: 1})
	observe("user", runrecord.ServingObservation{Outcome: runrecord.OutcomeFailed, Failure: "execution_failed", StartedUnixNS: 4, MeasuredNS: 1})
	observe("never", runrecord.ServingObservation{Recipe: never, Outcome: runrecord.OutcomeFailed, Failure: "execution_failed", StartedUnixNS: 1, MeasuredNS: 1})
	gate, err := runrecord.NewGateRecord(recipeID, environment, "0123456789abcdef0123456789abcdef01234567", runrecord.OutcomeSucceeded, "", 1,
		[]runrecord.GateStep{{Name: "interrupts", Phase: runrecord.PhaseTest, Outcome: runrecord.StepSucceeded, DurationNS: 1}})
	testcheck.NoError(t, err)
	batch := testcheck.Must(gate.Batch("validation/interrupts"))(t)
	batch.Lineage = append(batch.Lineage, artifact.DependencyLineage(gate.Result.ID, interrupt.ID)...)
	if _, err := store.Commit(ctx, batch); err != nil {
		t.Fatal(err)
	}
	summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)
	summary := summaries[recipeID]
	if summary == nil || summary.attempts != 2 || summary.failures != 1 {
		t.Fatalf("serving summary = %+v, want the two attempts of the user, not the validation run's, nor the failure a success with no commit ended", summary)
	}
	var none evaluation.BenchmarkSummary
	if cell := failureCell(summary); cell.Value != 0.5 || cell.Label != "1 failed and 0 cancelled of the newest 2 attempts" || cell.Contract.Origin != originServing || cell.Contract.Scope != recipeID {
		t.Fatalf("failure cell = %+v, want one failure in two attempts, scoped to the recipe's serving attempts", cell)
	}
	if cell := failureCell(&servingSummary{failureTally: failureTally{attempts: 2, failures: 2}}); cell.Value != 1 || cell.Label != "2 failed and 0 cancelled of the newest 2 attempts, and none succeeded" {
		t.Fatalf("failure cell of a recipe that never succeeded = %+v, want every attempt failed", cell)
	}
	if cell := firstOutputCell(recipe.TaskImageGen, none, false, summary); cell.Value != milliseconds(wholeOutputNS) || cell.Unit != "ms" {
		t.Fatalf("first-output cell = %+v, want the whole output's time", cell)
	}
	if cell := peakMemoryCell(none, false, summary); cell.Value != peak {
		t.Fatalf("peak-memory cell = %+v, want %d bytes", cell, peak)
	}
	// A recipe that has only failed still says where it ran, so its first success is compared with
	// that cell and reads as the failed share falling, not as Unknown for want of an environment.
	failing := failureCell(summaries[never])
	if failing.Value != 1 || failing.Environment != environment {
		t.Errorf("failure cell of a recipe that has only failed = %+v, want every attempt failed under its attempts' environment %s", failing, environment)
	}
	if cell := firstOutputCell(recipe.TaskImageGen, none, false, summaries[never]); cell.Measured() {
		t.Errorf("first-output cell of a recipe that has only failed = %+v, want a gap: no attempt took a timing", cell)
	}
	observe("first-success", runrecord.ServingObservation{Recipe: never, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: 2, MeasuredNS: wholeOutputNS})
	if summaries, err = servingByRecipe(ctx, store, onMachine{environment: true}); err != nil {
		t.Fatal(err)
	}
	if verdict, why := holds(metric.Failures, failing, failureCell(summaries[never])); verdict != holding {
		t.Fatalf("the first success of a recipe that had only failed = %q (%s), want it to hold against the failure cell before it", verdict, why)
	}
	const lostRecord = "a image-gen attempt before this one, whose record failed: refused"
	observe("lost-before", runrecord.ServingObservation{Recipe: never, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: 3, MeasuredNS: wholeOutputNS, Lost: []string{lostRecord}})
	summaries = testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)
	for name, cell := range map[string]Cell{"failure": failureCell(summaries[never]), "first-output": firstOutputCell(recipe.TaskImageGen, none, false, summaries[never])} {
		if cell.Measured() || cell.Value != 0 || !strings.Contains(cell.Reason, lostRecord) || cell.Contract.Scope != never {
			t.Errorf("%s cell of a recipe whose newest success names an attempt before it whose record was lost = %+v, want it unknown, naming the lost record", name, cell)
		}
	}
}

// TestServingTimingsReadTheMedianOfTheNewestMeasuredAttempts holds the
// memory cell to one attempt, the newest success that timed its model's
// load, as the cycle measures a recipe, and the timing cells to the median
// of the newest such attempts that ran its code, its run's (these name none,
// so they are one run's), with how far those stand from it as their spread.
// Two such attempts read midway between them and name the newer, so the
// older and slower of two still counts for half the cell. A request served
// from a resident session, which times no load, does not stand in for the
// measurement where it is the newest, and joins no median where it lies
// between two measured attempts, as a page's requests lie between two
// measurement runs. A timing the newest measured attempt did not take is not
// read from an older one, and one an older attempt did not take is no
// reading of zero beside the newer's. A stale benchmark record is read only
// where no attempt measured the cell. A recipe whose attempts never timed a
// load reads the median of its run's the same way, each joining the newest
// (SQA-777): its newest success had stood alone, so its run held one attempt
// however many it took.
func TestServingTimingsReadTheMedianOfTheNewestMeasuredAttempts(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	model := testutil.ArtifactID(t, artifact.KindModel, "measured-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "measured-environment")
	measuredRecipe, served := testutil.ArtifactID(t, artifact.KindRecipe, "measured-recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "served-recipe")
	silent, onceSilent := testutil.ArtifactID(t, artifact.KindRecipe, "silent-recipe"), testutil.ArtifactID(t, artifact.KindRecipe, "once-silent-recipe")
	between := testutil.ArtifactID(t, artifact.KindRecipe, "between-recipe")
	if _, err := store.Commit(ctx, artifact.Batch{Key: "measured/authorities", Artifacts: []artifact.Descriptor{{ID: model}, {ID: environment}, {ID: measuredRecipe}, {ID: served}, {ID: silent}, {ID: onceSilent}, {ID: between}}}); err != nil {
		t.Fatal(err)
	}
	const millisecond, peak = uint64(time.Millisecond), 5 << 30
	attempt := func(label string, activation artifact.ID, started int64, loadMS, prefillMS, decodeMS, tokens, devicePeak uint64) artifact.ID {
		t.Helper()
		value := runrecord.ServingObservation{
			Model: model, Recipe: activation, Environment: environment, Task: recipe.TaskInference,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: started, MeasuredNS: (prefillMS + decodeMS) * millisecond,
			Usage:     runrecord.ServingUsage{OutputTokens: tokens},
			Resources: runrecord.ServingResources{PeakDeviceBytes: devicePeak},
			Hardware:  []runrecord.ServingHardwareSample{{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: prefillMS * millisecond}},
			Phases:    []runrecord.PhaseMetric{{Phase: runrecord.PhaseDecode, DurationNS: decodeMS * millisecond}},
		}
		if loadMS != 0 {
			value.Phases = append(value.Phases, runrecord.PhaseMetric{Phase: runrecord.PhaseLoad, DurationNS: loadMS * millisecond})
		}
		observation := testcheck.Must(runrecord.NewServingObservation(value))(t)
		batch := testcheck.Must(observation.Batch("measured/" + label))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		return observation.ID
	}
	attempt("slow", measuredRecipe, 1, 9000, 200, 2000, 10, 2*peak)
	fast := attempt("fast", measuredRecipe, 2, 4000, 100, 1000, 80, peak)
	latest := attempt("page", measuredRecipe, 3, 0, 5, 200, 50, 0)
	attempt("page-older", served, 1, 0, 7, 400, 40, 0)
	page := attempt("page-newest", served, 2, 0, 5, 200, 50, 0)
	// The newest measured attempt of the silent recipe decoded no tokens; the one before it did.
	attempt("spoke", silent, 1, 4000, 100, 1000, 80, peak)
	attempt("silent", silent, 2, 4000, 100, 1000, 0, peak)
	// The other way round: the older measured attempt decoded no tokens and the newest did.
	attempt("once-silent", onceSilent, 1, 4000, 100, 1000, 0, peak)
	speaking := attempt("speaking", onceSilent, 2, 4000, 100, 1000, 80, peak)
	// A request from a resident session lies between two attempts that timed their load.
	attempt("between-slow", between, 1, 9000, 200, 2000, 10, 2*peak)
	attempt("between-page", between, 2, 0, 5, 200, 50, 0)
	resumed := attempt("between-fast", between, 3, 4000, 100, 1000, 80, peak)

	summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)
	stale := evaluation.BenchmarkSummary{FirstTokenMS: 250, DecodeTokensPerSecond: 4, LoadMS: 12000, PeakDeviceBytes: 2 * peak}
	comparison := testutil.ArtifactID(t, artifact.KindProfile, "benchmark-execution")
	staleData := testcheck.Must(json.Marshal(map[string]any{"record": latest, "code_commit": "0123456789abcdef0123456789abcdef01234567", "environment": environment, "comparison": comparison}))(t)
	testcheck.NoError(t, json.Unmarshal(staleData, &stale))
	summary := summaries[measuredRecipe]
	for name, cell := range map[string]Cell{
		"first output": firstOutputCell(recipe.TaskInference, stale, true, summary), "throughput": throughputCell(recipe.TaskInference, stale, true, summary),
		"load": loadCell(stale, true, summary), "peak": peakMemoryCell(stale, true, summary),
	} {
		// Two attempts timed their load: the slow one (200 ms prefill, 5 tok/s, 9 s load) and the fast one
		// (100 ms, 80 tok/s, 4 s). A timing reads midway between the two, with half their gap over that
		// as its spread, and names the fast one, the newer; the memory is the fast one's alone.
		want := map[string]float64{"first output": 150, "throughput": 42.5, "load": 6500, "peak": peak}[name]
		spread := map[string]float64{"first output": 50.0 / 150, "throughput": 37.5 / 42.5, "load": 2500.0 / 6500, "peak": 0}[name]
		if cell.Value != want || cell.Source != fast || cell.Contract.Origin != originServing || math.Abs(cell.Spread-spread) > 1e-9 {
			t.Errorf("%s = %+v, want %v with spread %v, named by the newer of the two attempts that timed their load", name, cell, want, spread)
		}
	}
	if cell := throughputCell(recipe.TaskInference, stale, true, summaries[silent]); cell.Value != stale.DecodeTokensPerSecond || cell.Contract.Origin != originBenchmark {
		t.Errorf("throughput of a recipe whose newest measured attempt decoded no tokens = %+v, want the benchmark's: the rate of the attempt before it does not stand in", cell)
	}
	if cell := throughputCell(recipe.TaskInference, stale, true, summaries[onceSilent]); cell.Value != 80 || cell.Spread != 0 || cell.Source != speaking {
		t.Errorf("throughput of a recipe whose older measured attempt decoded no tokens = %+v, want the newest attempt's 80 tok/s with no spread: a rate an attempt did not take is no reading of zero", cell)
	}
	if cell := firstOutputCell(recipe.TaskInference, stale, true, summaries[between]); cell.Value != 150 || cell.Source != resumed {
		t.Errorf("first output of attempts of 200 and 100 ms that timed their load, a request of 5 ms from a resident session between them = %+v, want the 150 ms midway between the two, named by the newer: the request between them joins no median", cell)
	}
	if cell := failureCell(summary); cell.Value != 0 || cell.Source != latest {
		t.Errorf("failure cell = %+v, want none failed since the newest success, read from the latest attempt", cell)
	}
	if cell := firstOutputCell(recipe.TaskInference, stale, true, summaries[served]); cell.Value != 6 || cell.Source != page || cell.Spread != 1.0/6 {
		t.Errorf("first output of a recipe no attempt loaded = %+v, want the 6 ms midway between its attempts of 7 and 5 ms, named by the newer", cell)
	}
	if cell := loadCell(stale, true, summaries[served]); cell.Value != stale.LoadMS || cell.Contract.Origin != originBenchmark {
		t.Errorf("load of a recipe no attempt loaded = %+v, want the benchmark's", cell)
	}
	for name, cell := range map[string]Cell{
		"first output": firstOutputCell(recipe.TaskInference, stale, true, nil), "throughput": throughputCell(recipe.TaskInference, stale, true, nil),
		"load": loadCell(stale, true, nil), "peak": peakMemoryCell(stale, true, nil),
	} {
		if cell.Source != latest || cell.CodeCommit != "0123456789abcdef0123456789abcdef01234567" || cell.Environment != environment || cell.Contract.Comparison != comparison {
			t.Errorf("benchmark %s lost its producing authorities: %+v", name, cell)
		}
	}
}

// TestPeakMemoryReadsASampledZero holds the peak-memory cell to what the
// attempts of a recipe measured. An attempt that sampled its device at its
// finish and held nothing measured zero: its model runs on the host, and
// the cell says so on the serving contract of its recipe. An attempt that
// sampled nothing, or whose only sample is the prefill that times its first
// output, measured no peak and stays a gap. Samples that held memory read
// as their peak, whatever the task, and a benchmark's peak fills in only
// where no attempt measured one. An attempt that lost part of its record
// (SQA-820) reads nothing: one that lost its finish sample holds no peak, so
// neither a benchmark's, a zero nor its whole request as its first output
// stands for what it lost, nor an older complete attempt's values; one whose
// policy was not bound, or that names an attempt before it whose record was
// lost, the same, a sampled zero among them.
func TestPeakMemoryReadsASampledZero(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	const wall, resident, peak = 2_000_000, 1 << 20, 3 << 20
	attempts := map[string][]runrecord.ServingHardwareSample{
		"host":      {{Stage: runrecord.ServingHardwareFinish, ElapsedNS: wall}},
		"unsampled": nil,
		"prefill":   {{Stage: runrecord.ServingHardwarePrefill, ElapsedNS: wall / 2}},
		"device": {
			{Stage: runrecord.ServingHardwareStart, DeviceCurrentBytes: resident, DevicePeakBytes: resident, DeviceAllocations: 1},
			{Stage: runrecord.ServingHardwareFinish, ElapsedNS: wall, DeviceCurrentBytes: resident, DevicePeakBytes: peak, DeviceAllocations: 1},
		},
	}
	model := testutil.ArtifactID(t, artifact.KindModel, "sampled-model")
	environment := testutil.ArtifactID(t, artifact.KindEvidence, "sampled-environment")
	authorities := []artifact.Descriptor{{ID: model}, {ID: environment}}
	recipes, observed := map[string]artifact.ID{}, map[string]artifact.ID{}
	for name := range attempts {
		recipes[name] = testutil.ArtifactID(t, artifact.KindRecipe, "sampled-recipe-"+name)
		authorities = append(authorities, artifact.Descriptor{ID: recipes[name]})
	}
	if _, err := store.Commit(ctx, artifact.Batch{Key: "sampled/authorities", Artifacts: authorities}); err != nil {
		t.Fatal(err)
	}
	for name, hardware := range attempts {
		observation := testcheck.Must(runrecord.NewServingObservation(runrecord.ServingObservation{
			Model: model, Recipe: recipes[name], Environment: environment, Task: recipe.TaskForecast,
			Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: 1, MeasuredNS: wall, Hardware: hardware,
		}))(t)
		batch := testcheck.Must(observation.Batch("sampled/" + name))(t)
		if _, err := store.Commit(ctx, batch); err != nil {
			t.Fatal(err)
		}
		observed[name] = observation.ID
	}
	summaries := testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)
	var none evaluation.BenchmarkSummary
	host := summaries[recipes["host"]]
	want := Cell{Unit: "bytes", Label: "0 bytes: runs on the host", Source: observed["host"], Environment: host.environment,
		Contract: Contract{Metric: "peak device memory", Origin: originServing, Scope: recipes["host"]}}
	if cell := peakMemoryCell(none, false, host); !cell.Measured() || !reflect.DeepEqual(cell, want) {
		t.Fatalf("peak-memory cell of an attempt that sampled a device holding nothing = %+v, want the measured zero %+v", cell, want)
	}
	if cell := firstOutputCell(recipe.TaskForecast, none, false, host); cell.Value != milliseconds(wall) {
		t.Fatalf("first-output cell = %+v, want the whole output's time: the finish sample is no prefill", cell)
	}
	for _, name := range []string{"unsampled", "prefill"} {
		if cell := peakMemoryCell(none, false, summaries[recipes[name]]); cell.Measured() || cell.Reason != "no benchmark or serving peak device memory" {
			t.Fatalf("peak-memory cell of the %s attempt = %+v, want the gap: nothing sampled its device at the finish", name, cell)
		}
	}
	benchmarked := evaluation.BenchmarkSummary{PeakDeviceBytes: 2 * peak}
	for _, withBenchmark := range []bool{false, true} {
		if cell := peakMemoryCell(benchmarked, withBenchmark, summaries[recipes["device"]]); cell.Value != peak || cell.Contract.Origin != originServing {
			t.Fatalf("peak-memory cell of samples that held memory = %+v, want the attempt's %d-byte peak, a benchmark beside it or not", cell, peak)
		}
	}
	if cell := peakMemoryCell(benchmarked, true, host); !reflect.DeepEqual(cell, want) {
		t.Fatalf("peak-memory cell of a measured zero beside a benchmark = %+v, want the attempt's zero", cell)
	}
	if cell := peakMemoryCell(benchmarked, true, summaries[recipes["unsampled"]]); cell.Value != 2*peak || cell.Contract.Origin != originBenchmark {
		t.Fatalf("peak-memory cell no attempt measured = %+v, want the benchmark's %d bytes", cell, 2*peak)
	}
	timedBenchmark := evaluation.BenchmarkSummary{PeakDeviceBytes: 2 * peak, FirstTokenMS: 5}
	for name, lossy := range map[string]runrecord.ServingObservation{
		"lost sample": {Lost: []string{"the finish hardware sample, which the device did not give: refused"}},
		"lost policy": {Hardware: attempts["device"], Lost: []string{"its serving policy, which could not be bound: unreadable"}},
		"lost before": {Hardware: attempts["host"], Lost: []string{"a forecast attempt before this one, whose record failed: refused"}},
	} {
		lostRecipe := testutil.ArtifactID(t, artifact.KindRecipe, "sampled-recipe-"+name)
		testcheck.Must(store.Commit(ctx, artifact.Batch{Key: "sampled/" + name + "/authority", Artifacts: []artifact.Descriptor{{ID: lostRecipe}}}))(t)
		older := runrecord.ServingObservation{Hardware: attempts["device"]}
		for at, attempt := range []runrecord.ServingObservation{older, lossy} {
			attempt.Model, attempt.Recipe, attempt.Environment, attempt.Task = model, lostRecipe, environment, recipe.TaskForecast
			attempt.Outcome, attempt.StartedUnixNS, attempt.MeasuredNS = runrecord.OutcomeSucceeded, int64(at+1), wall
			observation := testcheck.Must(runrecord.NewServingObservation(attempt))(t)
			testcheck.Must(store.Commit(ctx, testcheck.Must(observation.Batch(fmt.Sprintf("sampled/%s/%d", name, at)))(t)))(t)
		}
		read := testcheck.Must(servingByRecipe(ctx, store, onMachine{environment: true}))(t)[lostRecipe]
		for column, cell := range map[string]Cell{
			"peak memory": peakMemoryCell(timedBenchmark, true, read), "first output": firstOutputCell(recipe.TaskForecast, timedBenchmark, true, read), "failures": failureCell(read),
		} {
			if cell.Measured() || cell.Value != 0 || !strings.Contains(cell.Reason, lossy.Lost[0]) || cell.Contract.Origin != originServing {
				t.Errorf("%s cell of an attempt that %s = %+v, want it unknown on its serving contract, naming the loss", column, name, cell)
			}
		}
	}
}
