package pilot

import (
	"context"
	"errors"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/evaluation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

func releasedTextPolicy() evaluation.ExecutionPolicy {
	return evaluation.ExecutionPolicy{Lifecycle: evaluation.LifecycleIsolated, Prompting: evaluation.PromptingChatTemplate}
}

// mixedTextProof binds a consumer to the same ordered cases, scorer and chat protocol as the sealed questions.
func mixedTextProof(ctx context.Context, store *overgodb.Store, controls curation.ContextPanel, control SliceModel, measure string, record artifact.ID) (evaluation.EvaluationEvidence, error) {
	suite, err := ContextSuite(controls, measure)
	if err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	return textSuiteProof(ctx, store, suite, control, measure, record)
}

func textSuiteProof(ctx context.Context, store *overgodb.Store, suite any, control SliceModel, measure string, record artifact.ID) (evaluation.EvaluationEvidence, error) {
	id, err := recordEvidence(ctx, store, record, artifact.ID{})
	if err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	evidence, err := evaluation.RequireEvaluationEvidence(ctx, store, id)
	if err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	result, err := runrecord.RequireEvaluation(ctx, store, record)
	if err != nil || result.Verification != string(modelrecipe.StateVerified) || evidence.Evaluation != record || evidence.Recipe != control.Recipe {
		return evaluation.EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: unverified or foreign text consumer"))
	}
	if err := modelrecipe.RequireModelDefinitionBinding(ctx, store, evidence.ModelDefinition, control.Model, control.Recipe); err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	env, err := runrecord.RequireEnvironment(ctx, store, evidence.Environment)
	if err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	authority := evaluation.ExactAuthorities{ModelDefinition: evidence.ModelDefinition, RuntimeRecipe: control.Recipe, CodeCommit: evidence.CodeCommit, Environment: env, Execution: releasedTextPolicy()}
	if err := evaluation.VerifyTextResult(ctx, store, suite, authority, result, evidence, measure); err != nil {
		return evaluation.EvaluationEvidence{}, err
	}
	return evidence, nil
}

// RetrievalFilesDigest pins the 17 files behind the independent Qwen3-VL embedding oracle at 9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda.
const RetrievalFilesDigest = "63ba1a120efcfdf0ae7373a1bb7ad50028e6f9bb44eb644bc334cb268a714de4"

// releasedRetrieval reads the original cost and replays the two galleries from stored vectors alone.
func releasedRetrieval(ctx context.Context, store *overgodb.Store, id artifact.ID, controls curation.ContextPanel, slice ControlSliceDeclaration, text, images []RetrievalPair) (qualifiedRetrieval, error) {
	run, err := runrecord.RequireExactRun(ctx, store, id)
	if err != nil || run.Outcome != runrecord.OutcomeSucceeded || len(run.Outputs) != 2 {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: missing retrieval run"))
	}
	var report RetrievalReading
	var cost RetrievalCost
	for _, output := range run.Outputs {
		content, err := evaluation.RequireContent(ctx, store, output)
		if err != nil {
			return qualifiedRetrieval{}, err
		}
		switch content.Descriptor.Schema {
		case retrievalReadingContract.Schema:
			report, err = artifact.DecodeJSON[RetrievalReading](retrievalReadingContract, content, output)
		case retrievalCostContract.Schema:
			cost, err = artifact.DecodeJSON[RetrievalCost](retrievalCostContract, content, output)
		default:
			return qualifiedRetrieval{}, errors.New("evaluation: unexpected retrieval output")
		}
		if err != nil {
			return qualifiedRetrieval{}, err
		}
	}
	r := report.Runtime
	if run.Recipe != r.Recipe || run.CodeCommit != r.CodeCommit || run.Environment != r.Environment || r.Kernels != slice.Kernels || report.Slice != slice.ID || report.Native != slice.Protocol.NativeReceipt || report.Controls != controls.ID || uint64(cost.Elapsed) != run.MeasuredNS || cost.Calls < 0 || cost.Reused < 0 {
		return qualifiedRetrieval{}, errors.New("evaluation: retrieval bindings changed")
	}
	if _, err := runrecord.RequireEnvironment(ctx, store, r.Environment); err != nil {
		return qualifiedRetrieval{}, err
	}
	files, err := artifact.RequireJSON[map[string]string](ctx, store, artifact.JSONContract(artifact.KindFile, "overgo/retrieval-files/v1"), r.Files)
	if err != nil || r.Files.DigestHex() != RetrievalFilesDigest || r.Tokenizer.DigestHex() != files["tokenizer.json"] || r.Model.DigestHex() != "eec615e0ef4cd670d88f3fff347ba29e2435ceb684899505c820d485866a2e20" {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: unqualified embedding files or tokenizer"))
	}
	language, err := recipe.RequireDefinition(ctx, store, r.Recipe)
	if err != nil || language.Task != recipe.TaskInference || language.Model != r.Model {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: foreign retrieval model"))
	}
	policy, err := modelrecipe.ResolveRuntimePolicy(ctx, store, language)
	if err != nil || policy.ID != r.Policy {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: changed retrieval policy"))
	}
	projection, err := recipe.RequireDefinition(ctx, store, r.Projection)
	processor, bound := projection.PrimaryDependency(recipe.DependencyProcessorProfile)
	if err != nil || projection.Task != recipe.TaskProjection || projection.Model != r.Model || !bound || processor != r.Processor {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: changed image processor"))
	}
	for i, set := range [][]RetrievalPair{text, images} {
		observed := [][]RetrievalResult{report.Text, report.Images}[i]
		if len(observed) != len(set) {
			return qualifiedRetrieval{}, errors.New("evaluation: incomplete retrieval view")
		}
		for j, pair := range set {
			if observed[j].Pair != pair {
				return qualifiedRetrieval{}, errors.New("evaluation: changed retrieval case or family")
			}
		}
	}
	inputs, selected, err := report.replay(ctx, store)
	if err != nil || !slices.Equal(run.Inputs, inputs) || cost.Calls+cost.Reused != len(inputs)-3 {
		return qualifiedRetrieval{}, errors.Join(err, errors.New("evaluation: unmatched retrieval stages"))
	}
	return qualifiedRetrieval{r.Environment, controls, selected, cost, id}, nil
}
