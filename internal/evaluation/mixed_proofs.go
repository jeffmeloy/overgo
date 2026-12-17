package evaluation

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"overgo/internal/artifact"
	"overgo/internal/curation"
	"overgo/internal/modelrecipe"
	"overgo/internal/overgodb"
	"overgo/internal/recipe"
	"overgo/internal/runrecord"
)

func releasedTextPolicy() ExecutionPolicy {
	return ExecutionPolicy{Lifecycle: LifecycleIsolated, Prompting: PromptingChatTemplate}
}

// mixedTextProof binds a consumer to the same ordered cases, scorer and chat protocol as the sealed questions.
func mixedTextProof(ctx context.Context, store *overgodb.Store, controls curation.ContextPanel, control SliceModel, measure string, record artifact.ID) (EvaluationEvidence, error) {
	suite, err := ContextSuite(controls, measure)
	if err != nil {
		return EvaluationEvidence{}, err
	}
	return textSuiteProof(ctx, store, suite, control, measure, record)
}

func textSuiteProof(ctx context.Context, store *overgodb.Store, suite any, control SliceModel, measure string, record artifact.ID) (EvaluationEvidence, error) {
	id, err := recordEvidence(ctx, store, record, artifact.ID{})
	if err != nil {
		return EvaluationEvidence{}, err
	}
	evidence, err := RequireEvaluationEvidence(ctx, store, id)
	if err != nil {
		return EvaluationEvidence{}, err
	}
	result, err := runrecord.RequireEvaluation(ctx, store, record)
	if err != nil || result.Verification != string(modelrecipe.StateVerified) || evidence.Evaluation != record || evidence.Recipe != control.Recipe {
		return EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: unverified or foreign text consumer"))
	}
	if err := modelrecipe.RequireModelDefinitionBinding(ctx, store, evidence.ModelDefinition, control.Model, control.Recipe); err != nil {
		return EvaluationEvidence{}, err
	}
	env, err := runrecord.RequireEnvironment(ctx, store, evidence.Environment)
	if err != nil {
		return EvaluationEvidence{}, err
	}
	authority := ExactAuthorities{ModelDefinition: evidence.ModelDefinition, RuntimeRecipe: control.Recipe, CodeCommit: evidence.CodeCommit, Environment: env, Execution: releasedTextPolicy()}
	var expected Plan
	switch s := suite.(type) {
	case probabilityMassSuite:
		compiled, err := compileProbabilityMass(s)
		if err != nil {
			return EvaluationEvidence{}, err
		}
		expected, err = bindProbabilityMass(compiled, authority)
		if err != nil {
			return EvaluationEvidence{}, err
		}
		held, err := artifact.RequireJSON[probabilityMassReport](ctx, store, probabilityMassReportContract, evidence.Report)
		if err != nil || held.Plan != evidence.Plan || held.Dataset != evidence.Dataset || len(held.Observations) != len(s.Cases) {
			return EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: missing continuation readings"))
		}
		var mean float64
		for i, row := range held.Observations {
			if row.Name != s.Cases[i].Name || len(row.Values) != len(s.Cases[i].Candidates) || !(row.Mass >= 0 && row.Mass <= 1) {
				return EvaluationEvidence{}, errors.New("evaluation: changed continuation observations")
			}
			mean += row.Mass
		}
		if mean/float64(len(s.Cases)) != held.Mean || len(result.Metrics) != 1 || result.Metrics[0].Value != held.Mean {
			return EvaluationEvidence{}, errors.New("evaluation: inconsistent continuation reading")
		}
	case GeneratedAnswerSuite:
		compiled, err := CompileGeneratedAnswer(s)
		if err != nil {
			return EvaluationEvidence{}, err
		}
		expected, err = bindGeneratedAnswer(compiled, authority)
		if err != nil {
			return EvaluationEvidence{}, err
		}
		answers, err := CaseOutcomes(ctx, store, record)
		if err != nil || len(answers) != len(s.Cases) {
			return EvaluationEvidence{}, errors.Join(err, errors.New("evaluation: missing greedy answers"))
		}
		correct := 0
		for _, c := range s.Cases {
			ok, found := answers[c.Name]
			if !found {
				return EvaluationEvidence{}, errors.New("evaluation: changed greedy cases")
			}
			if ok {
				correct++
			}
		}
		if len(result.Metrics) != 1 || result.Metrics[0].Value != float64(correct)/float64(len(answers)) {
			return EvaluationEvidence{}, errors.New("evaluation: inconsistent greedy reading")
		}
	default:
		return EvaluationEvidence{}, errors.New("evaluation: unknown text consumer")
	}
	if expected.Identity() != evidence.Plan {
		return EvaluationEvidence{}, fmt.Errorf("evaluation: %s plan differs from released cases or protocol", measure)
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
		content, err := requireContent(ctx, store, output)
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
