package evaluation

import (
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/testcheck"
)

// publishSelectionEvidence publishes one complete evaluation evidence chain
// — committed recipe definition, plan authorities, sharded report, run,
// record, evidence — for a model of the given resource size, measuring the
// exact fixture metric at the given quality.
func publishSelectionEvidence(
	t *testing.T, store artifact.Repository, name string, resource uint64, quality float64,
) (artifact.ID, recipe.Definition) {
	t.Helper()
	definition := publishSelectionModel(t, store, name, resource)
	return publishSelectionEvaluation(t, store, definition, name, "base", quality), definition
}

// publishSelectionModel commits the model facts and candidate recipe for
// one named fixture model.
func publishSelectionModel(
	t *testing.T, store artifact.Repository, name string, resource uint64,
) recipe.Definition {
	t.Helper()
	ctx := t.Context()
	modelID := planID(t, artifact.KindModel, name+"-model")
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "routing/fixture/model/" + name,
		Artifacts: []artifact.Descriptor{
			{ID: modelID, Size: resource},
			{ID: planID(t, artifact.KindProfile, name+"-profile")},
			{ID: planID(t, artifact.KindModelDefinition, name+"-definition")},
			{ID: planID(t, artifact.KindEvidence, name+"-environment")},
		},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.InferenceWithModelDefinition(
		modelID, planID(t, artifact.KindProfile, name+"-profile"),
		planID(t, artifact.KindModelDefinition, name+"-definition"),
		recipe.PlacementHost, modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
	))(t)
	if _, _, err := modelrecipe.PublishCandidate(
		ctx, store, "routing/fixture/candidate/"+name, definition,
	); err != nil {
		t.Fatal(err)
	}
	return definition
}

// publishSelectionEvaluation evaluates one already-published fixture model
// once more, measuring the exact fixture metric at the given quality.
func publishSelectionEvaluation(
	t *testing.T, store artifact.Repository, definition recipe.Definition, name, tag string, quality float64,
) artifact.ID {
	t.Helper()
	ctx := t.Context()
	exact := testcheck.Must(CompileExact(exactFixture()))(t)
	plan := testcheck.Must(BindExact(exact, ExactAuthorities{
		ModelDefinition: planID(t, artifact.KindModelDefinition, name+"-definition"),
		RuntimeRecipe:   definition.ID,
		CodeCommit:      planTestCommit,
		Environment:     planEnvironment(t, name+"-environment"),
		Execution:       ExecutionPolicy{Lifecycle: LifecycleIsolated},
	}))(t)
	report := testcheck.Must(EvaluateExactSharded(ctx, store, exactGenerator{pieces: []string{"o", "k"}}, exact, plan, nil))(t)
	metrics := []runrecord.Metric{{Name: exactMetricName, Value: quality, Direction: runrecord.DirectionMaximize}}
	policy := testcheck.Must(newAcceptancePolicy(metrics))(t)
	evaluator := testcheck.Must(NewEvaluator(plan.identity, policy))(t)
	durationNS := uint64(10 + len(tag))
	run := testcheck.Must(runrecord.NewBoundRun(
		plan.body.RuntimeRecipe, runrecord.OutcomeSucceeded, []artifact.ID{plan.identity}, []artifact.ID{report}, "",
		plan.body.CodeCommit, plan.body.Environment, durationNS,
		[]runrecord.PhaseMetric{{Phase: runrecord.PhaseValidate, DurationNS: durationNS}},
	))(t)
	record := testcheck.Must(runrecord.NewEvaluation(plan.body.RuntimeRecipe, run.ID, plan.body.Dataset, metrics))(t)
	for _, batch := range []artifact.Batch{
		testcheck.Must(run.Batch("routing/fixture/" + name + "/" + tag + "/run"))(t),
		testcheck.Must(evaluationRecordBatch("routing/fixture/"+name+"/"+tag+"/evaluation", record))(t),
	} {
		if _, err := artifact.CommitBatch(ctx, store, batch); err != nil {
			t.Fatal(err)
		}
	}
	evidence := testcheck.Must(PublishEvaluationEvidence(ctx, store, plan, policy, evaluator, report, run, record))(t)
	return evidence.ID
}

// TestRoutingEvidenceDerivedSelection pins the live selection contract: candidates
// admit only through verified published evaluation evidence on the
// baseline's split measuring the baseline's metric, quality and threshold
// derive from those measurements, resource derives from the published model
// artifact size, the cheapest candidate meeting the baseline is selected,
// and the decision record commits to the store before the selection is
// returned — the benchmark substrate acting as a control input, with every
// decision on the record.
func TestRoutingEvidenceDerivedSelection(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	baseline, _ := publishSelectionEvidence(t, store, "incumbent", 8192, 0.5)
	cheapStrong, cheapDefinition := publishSelectionEvidence(t, store, "cheap-strong", 2048, 0.6)
	costlyStrong, _ := publishSelectionEvidence(t, store, "costly-strong", 16384, 0.9)
	cheapestWeak, _ := publishSelectionEvidence(t, store, "cheapest-weak", 1024, 0.3)

	decision := testcheck.Must(SelectServingRecipe(
		ctx, store, recipe.TaskInference, exactMetricName, baseline,
		[]artifact.ID{costlyStrong, cheapStrong, cheapestWeak},
	))(t)
	if decision.Selected != cheapDefinition.ID {
		t.Fatalf("selection = %s; the cheapest candidate meeting the baseline must win", decision.Selected)
	}
	if decision.Signal.QualityThreshold != 0.5 || decision.Signal.ThresholdEvidence != baseline ||
		decision.Signal.Capability != exactMetricName || len(decision.Candidates) != 3 {
		t.Fatalf("decision signal = %+v candidates=%d", decision.Signal, len(decision.Candidates))
	}
	content, found, err := artifact.ReadContent(ctx, store, decision.ID)
	if err != nil || !found {
		t.Fatalf("decision was not recorded: (%v, %v)", found, err)
	}
	recorded, err := modelrecipe.ParseRecipeRoutingDecision(content.Data)
	if err != nil || recorded.ID != decision.ID || recorded.Selected != decision.Selected {
		t.Fatalf("recorded decision = (%s, %v)", recorded.ID, err)
	}
	if _, err := SelectServingRecipe(ctx, store, recipe.TaskImageGen, exactMetricName,
		baseline, []artifact.ID{cheapStrong, costlyStrong}); err == nil {
		t.Fatal("inference measurements routed an image request")
	}
	workload := modelrecipe.RoutingWorkload{Seeds: [2]uint64{1, 2}, Requests: []modelrecipe.RoutingDemand{{
		Request: planID(t, artifact.KindFile, "request"), Family: strings.Repeat("f", 64), Bytes: 8192,
	}}}
	if _, err := ScreenServingRoutes(ctx, store, recipe.TaskInference, exactMetricName, baseline, []artifact.ID{cheapStrong}, workload); err == nil || !strings.Contains(err.Error(), "comparison families") {
		t.Fatal("admitted a sealed family", err)
	}

	if _, err := SelectServingRecipe(
		ctx, store, recipe.TaskInference, exactMetricName, costlyStrong,
		[]artifact.ID{cheapestWeak},
	); err == nil || !strings.Contains(err.Error(), "meets the routing threshold") {
		t.Fatalf("no eligible candidate still selected: %v", err)
	}
	if _, err := SelectServingRecipe(
		ctx, store, recipe.TaskInference, "unmeasured-metric", baseline,
		[]artifact.ID{cheapStrong},
	); err == nil || !strings.Contains(err.Error(), "does not measure") {
		t.Fatalf("unmeasured metric selected: %v", err)
	}
	forged := planID(t, artifact.KindEvidence, "never-published")
	if _, err := SelectServingRecipe(
		ctx, store, recipe.TaskInference, exactMetricName, baseline,
		[]artifact.ID{forged},
	); err == nil {
		t.Fatal("unadmitted candidate evidence selected")
	}
}

// A model catalogued by component manifest has a tiny manifest artifact;
// its routing cost is the recorded weights file on disk, so it must not
// win "cheapest" on the manifest's size, and a manifest with no recorded
// file has no resource evidence at all.
func TestRoutingResourceIsRecordedBytesNotManifestSize(t *testing.T) {
	t.Parallel()
	ctx := t.Context()
	store := overgodbtest.Open(t, t.TempDir())
	baseline, _ := publishSelectionEvidence(t, store, "incumbent", 8192, 0.5)
	cheapStrong, cheapDefinition := publishSelectionEvidence(t, store, "cheap-strong", 2048, 0.6)
	manifestModel := publishSelectionManifestModel(t, store, "manifest-model", 4096)
	manifestEvidence := publishSelectionEvaluation(t, store, manifestModel, "manifest-model", "base", 0.7)
	decision := testcheck.Must(SelectServingRecipe(
		ctx, store, recipe.TaskInference, exactMetricName, baseline,
		[]artifact.ID{manifestEvidence, cheapStrong},
	))(t)
	if decision.Selected != cheapDefinition.ID {
		t.Fatalf("selection = %s; the 4096-byte manifest model must not beat the 2048-byte model on its 172-byte manifest", decision.Selected)
	}
	for _, candidate := range decision.Candidates {
		if candidate.Model == manifestModel.Model && candidate.ResourceBytes != 4096 {
			t.Fatalf("manifest model resource = %d, want its 4096 recorded bytes", candidate.ResourceBytes)
		}
	}
	unsized := publishSelectionManifestModel(t, store, "unsized-manifest", 0)
	unsizedEvidence := publishSelectionEvaluation(t, store, unsized, "unsized-manifest", "base", 0.7)
	if _, err := SelectServingRecipe(
		ctx, store, recipe.TaskInference, exactMetricName, baseline, []artifact.ID{unsizedEvidence},
	); err == nil || !strings.Contains(err.Error(), "no recorded bytes") {
		t.Fatalf("manifest without recorded component bytes was admitted: %v", err)
	}
}

// publishSelectionManifestModel commits one fixture model catalogued by
// component manifest: the model identity is the manifest's, and the
// weights component carries the recorded bytes.
func publishSelectionManifestModel(
	t *testing.T, store artifact.Repository, name string, componentBytes uint64,
) recipe.Definition {
	t.Helper()
	ctx := t.Context()
	weightsID := planID(t, artifact.KindTensorSet, name+"-weights")
	manifest := testcheck.Must(artifact.NewManifest(artifact.KindModel, []artifact.Component{{
		Role: artifact.ComponentWeights, Name: "weights", Artifact: weightsID,
	}}))(t)
	modelID := manifest.ID
	if _, err := store.Commit(ctx, artifact.Batch{
		Key: "routing/fixture/model/" + name,
		Artifacts: []artifact.Descriptor{
			{ID: weightsID, Size: componentBytes},
			{ID: planID(t, artifact.KindProfile, name+"-profile")},
			{ID: planID(t, artifact.KindModelDefinition, name+"-definition")},
			{ID: planID(t, artifact.KindEvidence, name+"-environment")},
		},
		Manifests: []artifact.Manifest{manifest},
	}); err != nil {
		t.Fatal(err)
	}
	definition := testcheck.Must(modelrecipe.InferenceWithModelDefinition(
		modelID, planID(t, artifact.KindProfile, name+"-profile"),
		planID(t, artifact.KindModelDefinition, name+"-definition"),
		recipe.PlacementHost, modelrecipe.DecodeSessionRequest, recipe.ResidencyHostReference,
	))(t)
	if _, _, err := modelrecipe.PublishCandidate(ctx, store, "routing/fixture/candidate/"+name, definition); err != nil {
		t.Fatal(err)
	}
	return definition
}
