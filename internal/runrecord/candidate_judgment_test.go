package runrecord

import (
	"math"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/overgodbtest"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
)

// TestCandidateJudgmentRejectsIncompleteOrTransferredEvidence replays a matched control through the resource
// comparison a promotion reads, from runs and the observation streams bound to them as the evaluation campaign records
// both, and then each invalid input: a required observation removed from both sides, a swapped environment, a hidden
// failure, setup moved outside timing, and wall time traded for CPU or memory. Each is refused, or inconclusive where
// nothing regresses but nothing is shown to improve. The legitimate exclusions stand: a gain the lane observes whole,
// logical work compared without an environment, and a difference inside the measured noise envelope. A training
// decision takes one held-out verdict, so a refusal is not judged again into an approval.
func TestCandidateJudgmentRejectsIncompleteOrTransferredEvidence(t *testing.T) {
	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(t.TempDir(), "store"))
	id := func(kind artifact.Kind, label string) artifact.ID {
		t.Helper()
		return testutil.ArtifactID(t, kind, "candidate judgment "+label)
	}
	model, workload, recipeID := id(artifact.KindModel, "model"), id(artifact.KindProfile, "workload"), id(artifact.KindRecipe, "recipe")
	here, elsewhere := id(artifact.KindEvidence, "environment here"), id(artifact.KindEvidence, "environment elsewhere")
	for _, authority := range []artifact.ID{model, workload, recipeID, here, elsewhere} {
		testutil.PublishArtifact(t, store, authority)
	}
	const commit = "0123456789abcdef0123456789abcdef01234567"
	timed := []PhaseMetric{{Phase: PhaseLoad, DurationNS: 10}, {Phase: PhaseValidate, DurationNS: 90}}
	whole := func(wall, cpu, host, device uint64) []ResourceMeasure {
		return []ResourceMeasure{
			{Metric: ResourceWallNS, Value: wall}, {Metric: resourceCPUNS, Value: cpu},
			{Metric: ResourcePeakHostBytes, Value: host}, {Metric: ResourcePeakDeviceBytes, Value: device},
		}
	}
	// attempt is one measured run as the campaign records it: the run, under environment, and the stream bound to it,
	// which names hardware as its environment.
	type attempt struct {
		outcome               Outcome
		environment, hardware artifact.ID
		phases                []PhaseMetric
		measures              []ResourceMeasure
	}
	run := func(label string, measured attempt) ObservationStream {
		t.Helper()
		request, output := id(artifact.KindEvidence, label+" request"), id(artifact.KindEvidence, label+" output")
		testutil.PublishArtifact(t, store, request)
		testutil.PublishArtifact(t, store, output)
		wall := measured.measures[slices.IndexFunc(measured.measures, func(measure ResourceMeasure) bool { return measure.Metric == ResourceWallNS })].Value
		outputs, failure := []artifact.ID{output}, ""
		switch measured.outcome {
		case OutcomeFailed:
			outputs, failure = nil, "evaluation_failed"
		case OutcomeCancelled:
			outputs = nil
		}
		record := testcheck.Must(NewBoundRun(recipeID, measured.outcome, []artifact.ID{workload, request}, outputs, failure, commit,
			measured.environment, wall, measured.phases))(t)
		testcheck.Must(store.Commit(ctx, testcheck.Must(record.Batch("candidate-judgment/run/"+label))(t)))(t)
		fitness := testcheck.Must(NewResourceFitness(ResourceFitness{
			Scope:    ResourceScope{Surface: SurfaceEvaluation, Model: model, Hardware: measured.hardware, Workload: workload, Attempt: record.ID},
			Measures: measured.measures,
		}))(t)
		chunk := testcheck.Must(NewInitialObservationChunk(fitness, ObservationSampleExecution, wall))(t)
		testcheck.Must(commitObservationChunk(t, ctx, store, chunk))(t)
		stream, found, err := LoadObservationStream(ctx, store, record.ID, ObservationStreamBounds{MaxChunks: 1, MaxRawBytes: math.MaxUint64})
		if err != nil || !found {
			t.Fatalf("stream of %s = %v, %v", label, found, err)
		}
		return stream
	}
	succeeded := func(measures []ResourceMeasure) attempt {
		return attempt{outcome: OutcomeSucceeded, environment: here, hardware: here, phases: timed, measures: measures}
	}
	baseline := run("baseline", succeeded(whole(100, 100, 1_000, 2_000)))
	required := []ResourceMetric{ResourceWallNS, resourceCPUNS, ResourcePeakHostBytes, ResourcePeakDeviceBytes}
	compare := func(baseline ObservationStream, required []ResourceMetric, candidate ObservationStream) (ResourceFitnessComparison, error) {
		t.Helper()
		return CompareResourceFitness(ctx, store, []ResourceFitnessLane{{Name: ResourceLaneEvaluation, RequiredMetrics: required, Baseline: baseline, Candidate: candidate}})
	}

	control := testcheck.Must(compare(baseline, required, run("control", succeeded(whole(100, 100, 1_000, 2_000)))))(t)
	if control.StrictImprovement {
		t.Errorf("the matched control showed an improvement: %+v", control.Lanes[0])
	}
	gain := testcheck.Must(compare(baseline, required, run("gain", succeeded(whole(80, 90, 1_000, 2_000)))))(t)
	if !gain.StrictImprovement || !slices.Equal(gain.Lanes[0].StrictMetrics, []ResourceMeasure{{Metric: resourceCPUNS, Value: 10}, {Metric: ResourceWallNS, Value: 20}}) {
		t.Errorf("a gain the lane observes whole = %+v, want CPU 10 and wall 20 better", gain.Lanes[0])
	}

	wallOnly := []ResourceMeasure{{Metric: ResourceWallNS, Value: 100}}
	partial := run("partial baseline", succeeded(wallOnly))
	for _, refused := range []struct {
		name      string
		baseline  ObservationStream
		required  []ResourceMetric
		candidate attempt
		because   string
	}{
		{"a required observation removed from both sides", partial, required, succeeded(wallOnly), "lacks required metric"},
		{"a swapped environment", baseline, required,
			attempt{outcome: OutcomeSucceeded, environment: elsewhere, hardware: elsewhere, phases: timed, measures: whole(90, 90, 1_000, 2_000)}, "not comparable"},
		{"a stream bound to an environment its run did not run in", baseline, required,
			attempt{outcome: OutcomeSucceeded, environment: elsewhere, hardware: here, phases: timed, measures: whole(90, 90, 1_000, 2_000)}, "ran in"},
		{"a failure hidden behind a shorter wall", baseline, required,
			attempt{outcome: OutcomeFailed, environment: here, hardware: here, phases: timed, measures: whole(40, 40, 1_000, 2_000)}, "did not succeed"},
		{"a cancelled run as the candidate", baseline, required,
			attempt{outcome: OutcomeCancelled, environment: here, hardware: here, phases: timed, measures: whole(40, 40, 1_000, 2_000)}, "did not succeed"},
		{"setup moved outside timing", baseline, required,
			attempt{outcome: OutcomeSucceeded, environment: here, hardware: here, phases: []PhaseMetric{{Phase: PhaseValidate, DurationNS: 90}}, measures: whole(90, 90, 1_000, 2_000)}, "phases"},
		{"wall time traded for CPU", baseline, required, succeeded(whole(80, 150, 1_000, 2_000)), "regresses metric"},
		{"wall time traded for memory", baseline, required, succeeded(whole(80, 100, 1_500, 2_000)), "regresses metric"},
		{"wall time traded for device memory", baseline, required, succeeded(whole(80, 100, 1_000, 3_000)), "regresses metric"},
	} {
		t.Run(refused.name, func(t *testing.T) {
			candidate := run(refused.name, refused.candidate)
			if _, err := compare(refused.baseline, refused.required, candidate); err == nil || !strings.Contains(err.Error(), refused.because) {
				t.Fatalf("comparison error = %v, want a refusal that says %q", err, refused.because)
			}
		})
	}
	failedBaseline := run("failed baseline", attempt{outcome: OutcomeFailed, environment: here, hardware: here, phases: timed, measures: whole(100, 100, 1_000, 2_000)})
	if _, err := compare(failedBaseline, required, run("after a failed baseline", succeeded(whole(100, 100, 1_000, 2_000)))); err == nil ||
		!strings.Contains(err.Error(), "did not succeed") {
		t.Errorf("a failed baseline served as the control: %v", err)
	}

	// A wall gain where the CPU and memory it could be bought with go unobserved is no gain shown, and no regression:
	// the comparison stands, inconclusive.
	unseen := testcheck.Must(compare(partial, []ResourceMetric{ResourceWallNS}, run("unseen trade", succeeded([]ResourceMeasure{{Metric: ResourceWallNS, Value: 60}}))))(t)
	if unseen.StrictImprovement || len(unseen.Lanes[0].StrictMetrics) != 0 {
		t.Errorf("a wall gain with CPU and memory unobserved counted as an improvement: %+v", unseen.Lanes[0])
	}

	// Logical work says nothing of where it ran: two attempts that name no environment compare their tokens, and an
	// attempt that is no run has no run to read.
	logical := func(label string, tokens uint64) ObservationStream {
		t.Helper()
		scope := ResourceScope{Surface: SurfaceEvaluation, Model: model, Workload: workload, Attempt: id(artifact.KindEvidence, label+" attempt")}
		testutil.PublishArtifact(t, store, scope.Attempt)
		fitness := testcheck.Must(NewResourceFitness(ResourceFitness{Scope: scope, Measures: []ResourceMeasure{{Metric: ResourceOutputTokens, Value: tokens}}}))(t)
		testcheck.Must(commitObservationChunk(t, ctx, store, testcheck.Must(NewInitialObservationChunk(fitness, ObservationSampleExecution, 1))(t)))(t)
		stream, found, err := LoadObservationStream(ctx, store, scope.Attempt, ObservationStreamBounds{MaxChunks: 1, MaxRawBytes: math.MaxUint64})
		if err != nil || !found {
			t.Fatalf("stream of %s = %v, %v", label, found, err)
		}
		return stream
	}
	tokens := testcheck.Must(compare(logical("logical baseline", 10), []ResourceMetric{ResourceOutputTokens}, logical("logical candidate", 8)))(t)
	if !tokens.StrictImprovement {
		t.Errorf("fewer output tokens compared without an environment = %+v, want a gain", tokens.Lanes[0])
	}
	timedNowhere := func(label string) ObservationStream {
		t.Helper()
		scope := ResourceScope{Surface: SurfaceEvaluation, Model: model, Workload: workload, Attempt: id(artifact.KindEvidence, label+" attempt")}
		testutil.PublishArtifact(t, store, scope.Attempt)
		fitness := testcheck.Must(NewResourceFitness(ResourceFitness{Scope: scope, Measures: []ResourceMeasure{{Metric: ResourceWallNS, Value: 100}}}))(t)
		testcheck.Must(commitObservationChunk(t, ctx, store, testcheck.Must(NewInitialObservationChunk(fitness, ObservationSampleExecution, 100))(t)))(t)
		stream, _, err := LoadObservationStream(ctx, store, scope.Attempt, ObservationStreamBounds{MaxChunks: 1, MaxRawBytes: math.MaxUint64})
		testcheck.NoError(t, err)
		return stream
	}
	if _, err := compare(timedNowhere("timed nowhere baseline"), []ResourceMetric{ResourceWallNS}, timedNowhere("timed nowhere candidate")); err == nil ||
		!strings.Contains(err.Error(), "environment") {
		t.Errorf("wall time compared between attempts that name no environment: %v", err)
	}

	decision := testcheck.Must(NewTrainingDecision(id(artifact.KindRun, "training run"), recipeID, model,
		id(artifact.KindCheckpoint, "checkpoint"), id(artifact.KindEvidence, "trace")))(t)
	refusal := testcheck.Must(decision.Judged(id(artifact.KindEvaluation, "failing verdict"), false))(t)
	if refusal.State != trainingRefused {
		t.Fatalf("a failing verdict judged the decision %q", refusal.State)
	}
	if overturned, err := refusal.Judged(id(artifact.KindEvaluation, "a later verdict"), true); err == nil {
		t.Errorf("a refused decision was judged again into %q", overturned.State)
	}
}
