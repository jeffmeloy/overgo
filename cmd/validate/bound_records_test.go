package main

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"overgo/internal/artifact"
	"overgo/internal/evaluation"
	"overgo/internal/inference"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodbtest"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
	"overgo/internal/sequencescore"
	"overgo/internal/testcheck"
	"overgo/internal/testutil"
	"overgo/internal/tokenizer"
)

// benchmarkFixtureRuntime scores each candidate from its case's prompt alone
// and counts the cases it scores.
type benchmarkFixtureRuntime struct{ scored *int }

func (benchmarkFixtureRuntime) Generate(context.Context, string, inference.GenerateOptions) ([]tokenizer.TokenID, string, error) {
	return nil, "", errors.New("the benchmark fixture scores likelihoods only")
}

func (runtime benchmarkFixtureRuntime) ScoreContinuations(_ context.Context, prompt string, candidates []string) ([]sequencescore.Score, error) {
	*runtime.scored++
	scores := make([]sequencescore.Score, len(candidates))
	for index := range candidates {
		scores[index] = sequencescore.Score{LogProbability: -float64(len(prompt)%(index+3)+1) / 3, Tokens: 1}
	}
	return scores, nil
}

// TestBenchmarkDoesNotReuseUnknownExecution makes missing execution authority
// bind a fresh measurement, costed by comparable work another recipe measured
// and, where none did, ordered after every cell a record costs, while a
// complete real campaign is the record its re-run takes its protocol and cost from. Its command names no record: what
// a run asks its model again is decided where the answers are kept, by the
// code that gives them. A benchmark its model's declared domains exclude is
// inapplicable.
func TestBenchmarkDoesNotReuseUnknownExecution(t *testing.T) {
	t.Parallel()
	store := overgodbtest.Open(t, t.TempDir())
	authorities := evaluation.ListingAuthorities()
	data := testcheck.Must(json.Marshal(evaluation.MultipleChoiceSuite{
		Kind: evaluation.MultipleChoiceKind, Schema: "fixture/benchmark", Source: "store/mmlu",
		Normalization: sequencescore.NormalizationSum, Aggregation: evaluation.AggregationAccuracy,
		Cases: []evaluation.MultipleChoiceCase{{Name: "case-000", Prompt: "Question 0: word\nAnswer:", Candidates: []string{" A", " B", " C", " D"}}},
	}))(t)
	suite := testcheck.Must(evaluation.CompileSuite(data, authorities))(t)
	model := testutil.ArtifactID(t, artifact.KindModel, "unknown execution model")
	output := testutil.ArtifactID(t, artifact.KindEvaluation, "legacy report")
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "benchmark/authorities", Artifacts: []artifact.Descriptor{
		{ID: model}, {ID: authorities.ModelDefinition}, {ID: authorities.RuntimeRecipe}, {ID: suite.Descriptor().Dataset}, {ID: output},
	}}); err != nil {
		t.Fatal(err)
	}
	legacy := testcheck.Must(runrecord.NewRun(authorities.RuntimeRecipe, runrecord.OutcomeSucceeded, nil, []artifact.ID{output}, ""))(t)
	content := testcheck.Must(legacy.Content())(t)
	batch := testcheck.Must(artifact.NewDocumentBatch("benchmark/legacy-run", []artifact.Content{content}, legacy.Lineage(), nil))(t)
	if _, err := store.Commit(t.Context(), batch); err != nil {
		t.Fatal(err)
	}
	record := testcheck.Must(runrecord.NewEvaluation(authorities.RuntimeRecipe, legacy.ID, suite.Descriptor().Dataset, []runrecord.Metric{{Name: "accuracy", Value: 0.5, Direction: runrecord.DirectionMaximize}}))(t)
	recordContent := testcheck.Must(record.Content())(t)
	batch = testcheck.Must(artifact.NewDocumentBatch("benchmark/legacy-evaluation", []artifact.Content{recordContent}, record.Lineage(), nil))(t)
	if _, err := store.Commit(t.Context(), batch); err != nil {
		t.Fatal(err)
	}
	cell := ModelValidation{Model: model, Location: "C:/models/m.gguf", Recipe: authorities.RuntimeRecipe, Kind: recipe.TaskInference, Validation: "mmlu"}
	read := func(cell ModelValidation) ModelValidation {
		t.Helper()
		benchmarks := benchmarkEvidence{suites: []evaluation.CompiledSuite{suite}, evidence: evaluation.LatestEvidence(t.Context(), store, map[artifact.ID]string{suite.Descriptor().Dataset: "store/mmlu"}, 0, nil)}
		value := testcheck.Must(benchmarks.bind(t.Context(), store, cell))(t)
		return value
	}
	raw := evaluation.PromptingRawCompletion.Label()
	if value := read(cell); value.Cost != 0 || value.Protocol != raw {
		t.Errorf("unknown execution was bound: %+v, want a fresh raw measurement no record costs", value)
	}
	// A cell no record costs orders after every cell a record costs, however costly: a cost no record gives is not
	// known to be small.
	measured := cell
	measured.Model, measured.Cost = testutil.ArtifactID(t, artifact.KindModel, "measured model"), math.MaxInt64
	unknown := cell
	unknown.Cost = read(cell).Cost
	if plan := SelectValidation(Inputs{Registered: []ModelValidation{unknown, measured}}); len(plan.Background) != 2 || plan.Background[1].Model != model {
		t.Errorf("benchmarks ordered %+v, want the one no record costs after the one a record does", plan.Background)
	}
	platform := testcheck.Must(runrecord.NewEnvironment(runrecord.Environment{Host: "fixture", OS: "fixture", Arch: "fixture", Device: "fixture", Backend: "host", Driver: "fixture"}))(t)
	scored := 0
	evaluate := func(recipe artifact.ID) runrecord.Run {
		t.Helper()
		campaign := testcheck.Must(evaluation.NewIsolatedCampaign(store, benchmarkFixtureRuntime{scored: &scored}, modelrecipe.ProgramIdentity{
			Model: model, Definition: authorities.ModelDefinition, Recipe: recipe,
		}, platform, strings.Repeat("a", 40)))(t)
		suite = testcheck.Must(evaluation.CompileSuite(data, campaign.Authorities()))(t)
		fresh := testcheck.Must(campaign.Evaluate(t.Context(), suite))(t)
		return testcheck.Must(runrecord.RequireRun(t.Context(), store, fresh.Run))(t)
	}
	// Another recipe's measured evaluation of the family under the protocol is the comparable work the cell is costed by,
	// until its own recipe measures it.
	other := testutil.ArtifactID(t, artifact.KindRecipe, "comparable recipe")
	if _, err := store.Commit(t.Context(), artifact.Batch{Key: "benchmark/comparable", Artifacts: []artifact.Descriptor{{ID: other}}}); err != nil {
		t.Fatal(err)
	}
	comparable := evaluate(other)
	if bound := read(cell); bound.Cost != int64(comparable.MeasuredNS) || bound.Cost == 0 || bound.Protocol != raw {
		t.Errorf("a benchmark its recipe never measured was bound %+v, want the comparable run's wall %d", bound, comparable.MeasuredNS)
	}
	run := evaluate(authorities.RuntimeRecipe)
	bound := read(cell)
	if bound.Cost != int64(run.MeasuredNS) || bound.Protocol != raw || scored != 2 {
		t.Fatalf("known real execution was not retained: %+v, scored=%d", bound, scored)
	}
	_, args, err := reacquireCommand(bound, "C:/stores/selected")
	if err != nil || slices.Contains(args, "-replay") || !slices.Contains(args, "./cmd/evaluate") {
		t.Fatalf("a benchmark with a succeeded record runs as %v, %v; want an evaluate worker that names no record to replay", args, err)
	}

	// A DNA model's declaration admits no text suite: its cell is inapplicable
	// whatever its recipe recorded.
	cell.Modality = dnaModality
	if value := read(cell); value.Inapplicable == "" {
		t.Errorf("a benchmark the model's declaration excludes was bound: %+v", value)
	}
}
