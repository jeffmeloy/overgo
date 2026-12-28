package evaluation

import (
	"context"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/dataset"
	"overgo/internal/hostoptimizer"
	"overgo/internal/overgodb"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/recipecontract"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/trainingprogram"
)

func sameObjectiveContract(left, right trainingprogram.ObjectiveDocument) bool {
	right.Authority, right.Evidence = left.Authority, left.Evidence
	rebuilt, err := trainingprogram.NewObjective(right.ObjectiveSpec)
	return err == nil && rebuilt.ID == left.ID
}

func CommittedHeldoutVerdictPassed(
	ctx context.Context,
	reader artifact.Reader,
	id artifact.ID,
	current trainingprogram.ObjectiveDocument,
) (bool, error) {
	verdict, err := heldoutVerdictCodec().Require(ctx, reader, id)
	if err != nil {
		return false, err
	}
	objective, err := trainingprogram.LoadObjective(ctx, reader, verdict.Objective)
	if err != nil {
		return false, err
	}
	if !sameObjectiveContract(objective, current) {
		return false, fmt.Errorf("evaluation: verdict %s judged a different objective contract", id)
	}
	reports, err := reconstructHeldoutVerdict(ctx, reader, verdict, objective)
	if err != nil {
		return false, err
	}
	if !slices.Contains(current.Evidence, verdict.Observation) {
		return false, fmt.Errorf("evaluation: verdict %s training observation is not evidence of this objective", id)
	}
	return verdict.Passed && verdict.ReadGain(reports[0], reports[1]).Supported, nil
}

// heldoutFixture is a forecast or table objective bound to the training half
// of a real group split, its held-out view, and the held-out plan its metric
// compiles over the held-out records' cases.
type heldoutFixture struct {
	objective trainingprogram.ObjectiveDocument
	view      SFTEvaluationView
	plan      HeldoutPlan
	cases     []HeldoutCase
	split     dataset.SplitPlan
}

// heldoutCommit publishes, under key, the batch stage gives for it, with the artifacts declared beside it.
type heldoutCommit func(key string, stage func(string) (artifact.Batch, error), declared ...artifact.ID)

// heldoutCommitter commits into store for a test.
func heldoutCommitter(t *testing.T, store *overgodb.Store) heldoutCommit {
	return func(key string, stage func(string) (artifact.Batch, error), declared ...artifact.ID) {
		t.Helper()
		batch := testcheck.Must(stage(key))(t)
		for _, id := range declared {
			batch.Artifacts = append(batch.Artifacts, artifact.Descriptor{ID: id})
		}
		if _, err := artifact.Publish(t.Context(), store, batch); err != nil {
			t.Fatal(err)
		}
	}
}

// publishObjective commits the fixture's split, its dataset declared beside it, and its objective.
func (f heldoutFixture) publishObjective(commit heldoutCommit) {
	commit("test-split", func(key string) (artifact.Batch, error) { return f.split.PublicationBatch(key, nil) }, f.objective.Dataset)
	commit("test-objective", func(key string) (artifact.Batch, error) {
		content, err := f.objective.Content()
		return artifact.Batch{Key: key, Contents: []artifact.Content{content}}, err
	})
}

func newHeldoutFixture(t *testing.T, metric trainingprogram.EvaluationMetric) heldoutFixture {
	return heldoutGroups(t, metric, 6, 6)
}

func heldoutGroups(t *testing.T, metric trainingprogram.EvaluationMetric, count, groups int) heldoutFixture {
	t.Helper()
	derived := func(kind artifact.Kind, role string) artifact.ID {
		return testutil.ArtifactID(t, kind, "overgo/heldout-verdict-test/"+role)
	}
	source := derived(artifact.KindDataset, "dataset")
	var records []dataset.Record
	for index := range count + 6 {
		group := index
		if index < count {
			group %= groups
		}
		records = append(records, dataset.Record{ID: fmt.Sprintf("series/%02d", index), Group: fmt.Sprintf("series-%02d", group)})
	}
	split := testcheck.Must(dataset.SplitOf(source, 17, []dataset.PartitionRecords{
		{Name: "heldout", Records: records[:count]},
		{Name: "train", Records: records[count:]},
	}))(t)
	var training, heldout dataset.Membership
	for _, membership := range split.Memberships {
		switch membership.Partition {
		case "train":
			training = membership
		case "heldout":
			heldout = membership
		}
	}
	if len(training.Records) == 0 || len(heldout.Records) == 0 {
		t.Fatalf("split left a partition empty: train=%d heldout=%d", len(training.Records), len(heldout.Records))
	}
	kind, modality := trainingprogram.ObjectiveForecast, recipecontract.ModalityTimeSeries
	if metric == trainingprogram.MetricTableAccuracy {
		kind, modality = trainingprogram.ObjectiveTablePrediction, recipecontract.ModalityTable
	}
	objective := testcheck.Must(trainingprogram.NewObjective(trainingprogram.ObjectiveSpec{
		Name: "heldout-" + string(metric), Kind: kind,
		Signature: recipecontract.ModalitySignature{
			Inputs: []recipecontract.Modality{modality}, Outputs: []recipecontract.Modality{modality},
		},
		Dataset: source, Split: training.ID, Processors: []artifact.ID{derived(artifact.KindProfile, "processor")},
		Loss: derived(artifact.KindProfile, "loss"), Evaluation: derived(artifact.KindProfile, "evaluation"),
		Metric: metric, Evidence: []artifact.ID{derived(artifact.KindEvidence, "observation")},
		Authority: trainingprogram.ObjectiveAdaptive,
	}))(t)
	view := testcheck.Must(CompileSFTEvaluationView(objective, training, heldout))(t)
	var cases []HeldoutCase
	for index, record := range view.Records {
		cases = append(cases, HeldoutCase{Record: record.ID, Values: []float64{float64(index), 1}, Label: "rising"})
	}
	plan := testcheck.Must(CompileHeldoutPlan(objective, view, cases))(t)
	return heldoutFixture{objective: objective, view: view, plan: plan, cases: cases, split: split}
}

// heldoutTraining publishes a checkpoint that trained a stand-in model on
// training of source and returns what a verdict binds of it. With a store,
// it commits the checkpoint's record and a succeeded training session
// observing that model; without one, the observation is a stand-in.
func heldoutTraining(t *testing.T, store artifact.Repository, source, training artifact.ID) HeldoutTraining {
	t.Helper()
	ctx := t.Context()
	derived := func(kind artifact.Kind, role string) artifact.ID {
		return testutil.ArtifactID(t, kind, "overgo/heldout-training-test/"+role)
	}
	const parameters = 4
	plan := testcheck.Must(hostoptimizer.CompilePlan(parameters, []hostoptimizer.GroupSpec{{Name: "weight", End: parameters, Rows: 2, Cols: 2}}))(t)
	config := testcheck.Must(trainingprogram.BuiltinOptimizerPolicy().Config(parameters))(t)
	muon := testcheck.Must(hostoptimizer.New(make([]float32, parameters), slices.Repeat([]float32{1}, parameters), plan, config))(t)
	muon.Step()
	state := muon.Snapshot()
	model, rng := derived(artifact.KindModel, "model"), derived(artifact.KindProfile, "rng")
	parent := t.TempDir()
	if provider, ok := store.(artifact.DataRootProvider); ok {
		checkpointsRoot := provider.DataRoots().Checkpoints
		testcheck.NoError(t, os.MkdirAll(checkpointsRoot, 0o700))
		parent = testcheck.Must(os.MkdirTemp(checkpointsRoot, "heldout-*"))(t)
	}
	directory := filepath.Join(parent, "checkpoint")
	checkpoint := testcheck.Must(trainingprogram.PublishCheckpoint(directory, trainingprogram.CheckpointSpec{
		RunPlan: derived(artifact.KindRecipe, "run plan"), Program: derived(artifact.KindRecipe, "program"), Model: model,
		Dataset: source, Split: training, Stream: trainingprogram.DatasetState{Identity: derived(artifact.KindProfile, "stream"), Position: 1},
		Optimizer: state, ParameterCount: state.Parameters(),
		RNG:        []trainingprogram.RNGState{{Name: "augmentation", Algorithm: rng}, {Name: "data", Algorithm: rng}},
		Processors: []artifact.ID{derived(artifact.KindProfile, "processor")},
		Lineage:    []trainingprogram.LineageParent{{Artifact: model, Relation: artifact.RelationTrainedFrom}},
	}, func(stage string) error {
		return os.WriteFile(filepath.Join(stage, trainingprogram.CheckpointWeights), []byte("trained weights"), 0o600)
	}))(t)
	result := HeldoutTraining{Observation: derived(artifact.KindEvidence, "observation"), Model: model, Trained: checkpoint, Inputs: derived(artifact.KindProfile, "inputs")}
	if store == nil {
		return result
	}
	record := testcheck.Must(checkpoint.Batch("test-checkpoint/"+checkpoint.ID().String(), directory))(t)
	environment := testcheck.Must(runrecord.CurrentEnvironment("cpu", "host"))(t)
	environmentContent := testcheck.Must(environment.Content())(t)
	recipeID := derived(artifact.KindRecipe, "recipe")
	record.Artifacts = append(record.Artifacts, artifact.Descriptor{ID: model}, artifact.Descriptor{ID: recipeID})
	record.Contents = append(record.Contents, environmentContent)
	if _, err := artifact.Publish(ctx, store, record); err != nil {
		t.Fatal(err)
	}
	observation := testcheck.Must(runrecord.PublishServingObservation(ctx, store, runrecord.ServingObservation{
		Model: model, Recipe: recipeID, Environment: environment.ID,
		Task: recipe.TaskTraining, Outcome: runrecord.OutcomeSucceeded, StartedUnixNS: 1, MeasuredNS: 1,
	}))(t)
	result.Observation = observation.ID
	return result
}

// score reports each held-out case's values shifted by offset and labeled
// label, as a model's forecasts would be.
func (f heldoutFixture) score(t *testing.T, offset float64, label string) HeldoutReport {
	t.Helper()
	var observations []HeldoutObservation
	for _, target := range f.cases {
		values := make([]float64, len(target.Values))
		for index, value := range target.Values {
			values[index] = value + offset
		}
		observations = append(observations, HeldoutObservation{Record: target.Record, Values: values, Label: label})
	}
	report := testcheck.Must(f.plan.Score(observations))(t)
	return report
}

// TestHeldoutVerdictRequiresStrictGainOnDeclaredMetric holds the verdict to
// the metric the objective declares, in that metric's direction: a trained
// model passes only by strictly improving it over the base model on the
// same held-out plan. An equal score, a metric no numeric scorer measures,
// reports scored for another objective's view, and a checkpoint that
// trained on another membership or model are refused or fail.
func TestHeldoutVerdictRequiresStrictGainOnDeclaredMetric(t *testing.T) {
	t.Parallel()
	forecast := newHeldoutFixture(t, trainingprogram.MetricForecastMAE)
	observation := heldoutTraining(t, nil, forecast.objective.Dataset, forecast.view.TrainingMembership)
	base, better, same := forecast.score(t, 2, "falling"), forecast.score(t, 1, "falling"), forecast.score(t, -2, "falling")
	for name, mismatched := range map[string]HeldoutTraining{
		"another membership": heldoutTraining(t, nil, forecast.objective.Dataset, forecast.view.HeldoutMembership),
		"another model":      {Observation: observation.Observation, Model: forecast.objective.Dataset, Trained: observation.Trained, Inputs: observation.Inputs},
	} {
		if _, err := JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, better, mismatched); err == nil {
			t.Fatalf("a checkpoint that trained %s was judged", name)
		}
	}
	verdict, err := JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, better, observation)
	if err != nil || !verdict.Passed || verdict.BaselineValue != 2 || verdict.CandidateValue != 1 {
		t.Fatalf("a lower held-out MAE = (%+v, %v), want a passed verdict", verdict, err)
	}
	if verdict, err := JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, same, observation); err != nil || verdict.Passed {
		t.Fatalf("an equal held-out MAE = (passed=%t, %v), want a failed verdict", verdict.Passed, err)
	}
	if verdict, err := JudgeHeldout(forecast.objective, forecast.view, forecast.plan, better, base, observation); err != nil || verdict.Passed {
		t.Fatalf("a higher held-out MAE = (passed=%t, %v), want a failed verdict", verdict.Passed, err)
	}

	table := newHeldoutFixture(t, trainingprogram.MetricTableAccuracy)
	wrong, right := table.score(t, 0, "falling"), table.score(t, 0, "rising")
	if verdict, err := JudgeHeldout(table.objective, table.view, table.plan, wrong, right, observation); err != nil || !verdict.Passed {
		t.Fatalf("a higher held-out label accuracy = (passed=%t, %v), want a passed verdict", verdict.Passed, err)
	}
	if _, err := JudgeHeldout(forecast.objective, table.view, table.plan, wrong, right, observation); err == nil {
		t.Fatal("reports scored on another objective's view were judged")
	}

	psnr := forecast.objective
	psnr.Metric = trainingprogram.MetricImagePSNRUnit
	if _, err := JudgeHeldout(psnr, forecast.view, forecast.plan, base, better, observation); err == nil {
		t.Fatal("a metric no held-out numeric scorer measures was judged")
	}
}

// Six independent wins have a one-sided tail of 1/64, five have 1/32.
// Ties and related records cannot make up the difference.
func TestAVerdictNeedsAGainItsCasesSupport(t *testing.T) {
	t.Parallel()
	for _, test := range []struct {
		cases, groups int
		supported     bool
	}{{1, 1, false}, {2, 2, false}, {3, 3, false}, {6, 3, false}, {6, 6, true}} {
		table := heldoutGroups(t, trainingprogram.MetricTableAccuracy, test.cases, test.groups)
		session := heldoutTraining(t, nil, table.objective.Dataset, table.view.TrainingMembership)
		wrong, right := table.score(t, 0, "falling"), table.score(t, 0, "rising")
		verdict := testcheck.Must(JudgeHeldout(table.objective, table.view, table.plan, wrong, right, session))(t)
		gain := verdict.ReadGain(wrong, right)
		if !verdict.Passed || gain.Supported != test.supported || gain.Gain <= 0 || gain.Detectable != 0 || gain.Cases != test.cases {
			t.Errorf("%d identical improvements in %d groups gave %+v, want supported %t", test.cases, test.groups, gain, test.supported)
		}
	}
	// With one loss, seven wins have tail 9/256 and eight have 10/512.
	// The baseline misses every forecast by two.
	for _, test := range []struct {
		name              string
		misses            []float64
		passed, supported bool
	}{
		{"one case improves", []float64{1, 2, 2, 2, 2, 2}, true, false},
		{"five wins and a tie", []float64{2, 1, 1, 1, 1, 1}, true, false},
		{"six wins and a tie", []float64{2, 1, 1, 1, 1, 1, 1}, true, true},
		{"seven wins and a loss", []float64{3, 1, 1, 1, 1, 1, 1, 1}, true, false},
		{"eight wins and a loss", []float64{3, 1, 1, 1, 1, 1, 1, 1, 1}, true, true},
		{"six wins dominated by one case", []float64{0, 1.99, 1.99, 1.99, 1.99, 1.99}, true, false},
		{"all worse", []float64{3, 3, 3, 3, 3, 3}, false, false},
		{"every case improves", []float64{1, 1.01, 1.02, 1.03, 1.04, 1.05}, true, true},
		{"every case improves alike", []float64{1, 1, 1, 1, 1, 1}, true, true},
		{"nothing moves", []float64{2, 2, 2, 2, 2, 2}, false, false},
	} {
		forecast := heldoutGroups(t, trainingprogram.MetricForecastMAE, len(test.misses), len(test.misses))
		observation := heldoutTraining(t, nil, forecast.objective.Dataset, forecast.view.TrainingMembership)
		base := forecast.score(t, 2, "falling")
		var observations []HeldoutObservation
		for index, target := range forecast.cases {
			values := slices.Clone(target.Values)
			for at := range values {
				values[at] += test.misses[index]
			}
			observations = append(observations, HeldoutObservation{Record: target.Record, Values: values, Label: "other"})
		}
		candidate := testcheck.Must(forecast.plan.Score(observations))(t)
		verdict := testcheck.Must(JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, candidate, observation))(t)
		gain := verdict.ReadGain(base, candidate)
		if verdict.Passed != test.passed || gain.Supported != test.supported || gain.Cases != len(test.misses) {
			t.Errorf("%s: passed %t, gain %+v; want passed %t, supported %t", test.name, verdict.Passed, gain, test.passed, test.supported)
		}
		retention := verdict.retention("forecast", base, candidate)
		required := retention.Power.Wins
		if (required > 0 && int(gain.Signs.Wins) >= required && gain.Gain > gain.Detectable) != gain.Supported {
			t.Errorf("%s: required wins %d disagree with verdict %+v", test.name, required, gain)
		}
		if retention.Power != HeldoutPower(len(test.misses), int(gain.Signs.Ties)) || retention.UnitLosses.Pairs != gain.Signs.Pairs {
			t.Errorf("%s: retention power %+v differs from verdict signs %+v", test.name, retention.Power, gain.Signs)
		}
	}
	forecast := newHeldoutFixture(t, trainingprogram.MetricForecastMAE)
	observation := heldoutTraining(t, nil, forecast.objective.Dataset, forecast.view.TrainingMembership)
	base := forecast.score(t, 2, "falling")
	better := forecast.score(t, 1, "falling")
	verdict := testcheck.Must(JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, better, observation))(t)
	if verdict.ReadGain(base, forecast.score(t, 0, "falling")).Supported {
		t.Error("a different report supported the verdict")
	}
	better.records[0].Record = "another"
	if verdict.ReadGain(base, better).Supported {
		t.Error("reports over different records supported a gain")
	}
	preference := preferenceTargetReport{Records: make([]preferenceRecordResult, 2)}
	preference.Records[1].Loss = 3
	if scores := preference.heldout().RecordScores(); len(scores) != 2 || scores[1].Value != 3 {
		t.Errorf("a preference report keeps %v", scores)
	}
	unpaired := unpairedTargetReport{Records: make([]unpairedRecordResult, 2)}
	if scores := unpaired.heldout([]float64{1, 2}).RecordScores(); len(scores) != 2 || scores[1].Value != 2 {
		t.Errorf("an unpaired report keeps %v", scores)
	}
}

// Older v2 verdicts retain their strict gain and identity on replay. Six
// improvements from three groups used to clear the spread check alone.
func TestHeldoutReplayWithholdsSupportFromRelatedWins(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Create(t, filepath.Join(t.TempDir(), "store"))
	f := heldoutGroups(t, trainingprogram.MetricForecastMAE, 6, 3)
	commit := heldoutCommitter(t, store)
	f.publishObjective(commit)
	session := heldoutTraining(t, store, f.objective.Dataset, f.view.TrainingMembership)
	base, trained := f.score(t, 2, "falling"), f.score(t, 1, "falling")
	verdict := testcheck.Must(JudgeHeldout(f.objective, f.view, f.plan, base, trained, session))(t)
	commit("view", f.view.Batch, f.objective.Processors...)
	commit("plan", f.plan.Batch)
	commit("base", base.Batch)
	commit("trained", trained.Batch)
	commit("verdict", verdict.Batch)
	stored := testcheck.Must(heldoutVerdictCodec().Require(t.Context(), store, verdict.ID))(t)
	if stored.Version != artifact.SecondDocumentVersion || !stored.Passed {
		t.Fatalf("stored strict gain changed: %+v", stored)
	}
	var got EvalSummary
	testcheck.NoError(t, VisitHeldoutVerdicts(t.Context(), store, func(_ artifact.ID, _, trained EvalSummary) error {
		got = trained
		return nil
	}, nil))
	if got.Record != verdict.ID || got.Supported || got.Cases != 6 || got.Metrics[string(verdict.Metric)] != 1 {
		t.Fatalf("replayed verdict = %+v, want the original measurement without support", got)
	}
}

// TestCommittedVerdictRescoresItsReports approves a committed forecast
// verdict only when each of its reports is what the cases it retains score
// to: a trained report that omits a held-out case, or one whose mean error
// was lowered without its cases, judges as passed but is refused once
// committed.
func TestCommittedVerdictRescoresItsReports(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Create(t, filepath.Join(t.TempDir(), "store"))
	forecast := newHeldoutFixture(t, trainingprogram.MetricForecastMAE)
	commit := heldoutCommitter(t, store)
	forecast.publishObjective(commit)
	session := heldoutTraining(t, store, forecast.objective.Dataset, forecast.view.TrainingMembership)
	spec := forecast.objective.ObjectiveSpec
	spec.Evidence = append(slices.Clone(spec.Evidence), session.Observation)
	current := testcheck.Must(trainingprogram.NewObjective(spec))(t)
	base, better := forecast.score(t, 2, "falling"), forecast.score(t, 1, "falling")
	commit("test-view", forecast.view.Batch, forecast.objective.Processors...)
	commit("test-plan", forecast.plan.Batch)
	commit("test-base", base.Batch)
	judge := func(key string, candidate HeldoutReport, wantPassed bool) (bool, error) {
		t.Helper()
		commit(key+"-report", candidate.Batch)
		verdict, err := JudgeHeldout(forecast.objective, forecast.view, forecast.plan, base, candidate, session)
		if err != nil || verdict.Passed != wantPassed {
			t.Fatalf("%s verdict = (passed=%t, %v), want passed=%t", key, verdict.Passed, err, wantPassed)
		}
		commit(key, verdict.Batch)
		passed, approvalErr := CommittedHeldoutVerdictPassed(ctx, store, verdict.ID, current)
		var visited []EvalSummary
		visitErr := VisitHeldoutVerdicts(ctx, store, func(_ artifact.ID, _, trained EvalSummary) error {
			visited = append(visited, trained)
			return nil
		}, nil)
		if approvalErr != nil {
			if visitErr == nil || len(visited) != 0 {
				t.Fatalf("%s invalid verdict reached reporting: %+v, %v", key, visited, visitErr)
			}
			// Told to go on, the visit reports the verdicts it cannot read and ends without error.
			var unreadable []artifact.ID
			if err := VisitHeldoutVerdicts(ctx, store, func(artifact.ID, EvalSummary, EvalSummary) error { return nil }, func(_, observation artifact.ID, _ error) {
				unreadable = append(unreadable, observation)
			}); err != nil || len(unreadable) == 0 {
				t.Fatalf("%s tolerant visit = (%v, %v), want the unreadable verdict reported and no error", key, unreadable, err)
			}
		} else if visitErr != nil || len(visited) == 0 || visited[0].Record != verdict.ID || visited[0].Metrics[string(verdict.Metric)] != verdict.CandidateValue {
			t.Fatalf("%s reporting = (%+v, %v), want the reconstructed value including a valid loss", key, visited, visitErr)
		}
		return passed, approvalErr
	}
	if passed, err := judge("test-honest", better, true); err != nil || !passed {
		t.Fatalf("the honest committed verdict = (%t, %v), want passed", passed, err)
	}
	if passed, err := judge("test-loss", forecast.score(t, 3, "falling"), false); err != nil || passed {
		t.Fatalf("the valid losing verdict = (%t, %v), want measured but not passed", passed, err)
	}
	retained := testcheck.Must(numericTargetReportCodec().Require(ctx, store, better.ID()))(t)
	omitted := numericTargetReportCodec().Clone(retained)
	omitted.Records = omitted.Records[1:]
	omitted.Metrics[0].Value = 0
	for _, record := range omitted.Records {
		omitted.Metrics[0].Value += record.Scores[0].Value / float64(len(omitted.Records))
	}
	lowered := numericTargetReportCodec().Clone(retained)
	lowered.Metrics[0].Value /= 2
	for name, report := range map[string]numericTargetReport{"omitted": omitted, "lowered": lowered} {
		tampered := testcheck.Must(numericTargetReportCodec().New(report))(t)
		if passed, err := judge("test-"+name, tampered.heldout(), true); err == nil || passed || !strings.Contains(err.Error(), "does not rescore") {
			t.Fatalf("a committed verdict on the %s report = (%t, %v), want it refused", name, passed, err)
		}
	}
}

// A report can exist without a complete verdict, and a canonical report can
// still omit a record. Neither is a measurement the next run can use.
func TestHeldoutBaseRequiresCompleteEvidence(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	_, store := overgodbtest.DataRoot(t)
	f := newHeldoutFixture(t, trainingprogram.MetricForecastMAE)
	commit := heldoutCommitter(t, store)
	f.publishObjective(commit)
	session := heldoutTraining(t, store, f.objective.Dataset, f.view.TrainingMembership)
	base, candidate := f.score(t, 1, "falling"), f.score(t, 2, "falling")
	commit("view", f.view.Batch, f.objective.Processors...)
	commit("plan", f.plan.Batch)
	commit("base", base.Batch)
	commit("candidate", candidate.Batch)
	publish := func(name string, baseline HeldoutReport) artifact.ID {
		t.Helper()
		v := testcheck.Must(JudgeHeldout(f.objective, f.view, f.plan, baseline, candidate, session))(t)
		commit(name, v.Batch)
		return v.ID
	}
	publish("legacy", base)
	session.Passes = HeldoutPasses{Comparison: testutil.ArtifactID(t, artifact.KindProfile, "comparison"), BaseNS: 1, CandidateNS: 2}
	if got, source, err := ReuseHeldoutBase(ctx, store, f.objective, f.plan, session); err != nil || source.Valid() || got.ID().Valid() {
		t.Fatalf("a verdict without scoring provenance supplied %s from %s: %v", got.ID(), source, err)
	}
	id := publish("loss", base)
	if got, source, err := ReuseHeldoutBase(ctx, store, f.objective, f.plan, session); err != nil || source != id || got.ID() != base.ID() || !slices.Equal(got.RecordScores(), base.RecordScores()) {
		t.Fatalf("valid base on a losing run: %s from %s, %v", got.ID(), source, err)
	}
	refuse := func(reader artifact.Reader, request HeldoutTraining, why string) {
		t.Helper()
		got, source, err := ReuseHeldoutBase(ctx, reader, f.objective, f.plan, request)
		if err == nil || !strings.Contains(err.Error(), why) || got.ID().Valid() || source.Valid() {
			t.Errorf("want refusal for %q, got %s from %s, %v", why, got.ID(), source, err)
		}
	}
	refuse(changedRunEdges{Reader: store, run: id}, session, "lineage")
	other := session
	other.Model = testutil.ArtifactID(t, artifact.KindModel, "other")
	refuse(store, other, "another base model")
	other = session
	other.Inputs = testutil.ArtifactID(t, artifact.KindProfile, "other inputs")
	refuse(store, other, "disagrees")
	partial := testcheck.Must(numericTargetReportCodec().Require(ctx, store, base.ID()))(t)
	partial.Records = partial.Records[1:]
	omitted := testcheck.Must(numericTargetReportCodec().New(partial))(t).heldout()
	commit("partial", omitted.Batch)
	session.Passes.Comparison = testutil.ArtifactID(t, artifact.KindProfile, "partial")
	publish("incomplete", omitted)
	refuse(store, session, "does not rescore")
}

func TestHeldoutPowerMatchesExactVerdict(t *testing.T) {
	t.Parallel()
	// The approval test uses the one-sided normal tail at two standard
	// errors. Its exact sign count drops ties, unlike the 5% audit.
	for _, tc := range []struct{ groups, ties, required int }{
		{5, 0, 0}, {6, 0, 6}, {6, 1, 0}, {7, 1, 6}, {7, 7, 0}, {11, 2, 8},
	} {
		p := HeldoutPower(tc.groups, tc.ties)
		if p.Alpha != gainTail || p.Pairs != tc.groups-tc.ties || p.Wins != tc.required || p.Power != 0.8 {
			t.Fatalf("%+v gave %+v", tc, p)
		}
		if p.Wins == 0 && (p.Reason == "" || !strings.Contains(p.WinDesign(), "least_detectable_win_rate=unknown")) {
			t.Fatalf("impossible design %s", p.WinDesign())
		}
		if p.Wins == 6 && (math.Pow(0.5+p.MDE, 6) < p.Power || math.Pow(math.Nextafter(0.5+p.MDE, 0), 6) >= p.Power || !strings.Contains(p.WinDesign(), "required_wins=6 least_detectable_win_rate=0.96")) {
			t.Fatalf("six unanimous wins require rate 0.8^(1/6), got %s", p.WinDesign())
		}
	}
	if MinimumHeldoutGroups() != 6 || SignPower(5).Wins != 5 {
		t.Fatal("the held-out design and audit lost their distinct thresholds")
	}

	var rows []dataset.Record
	for i := range 7 {
		rows = append(rows, dataset.Record{ID: fmt.Sprint(i), Group: fmt.Sprint(i)})
	}
	// An existing bounded objective must also use whole independent groups.
	rows = append(rows, dataset.Record{ID: "7", Group: "0"})
	m := dataset.Membership{Records: rows}
	if CheckHeldoutDesign(m, 6) == nil || CheckHeldoutDesign(m, 0) != nil ||
		CheckHeldoutDesign(dataset.Membership{Records: rows[:5]}, 0) == nil {
		t.Fatal("the scoring boundary must preserve whole openings and enough signs")
	}
}
